//! WGSL translation and shader reflection for the Vulkan backend.
//!
//! All Naga parsing, capability validation, AST type/binding reflection, and SPIR-V 1.3
//! emission are implemented centrally in [`crate::reflect::compile`]. This module maps
//! [`crate::reflect::ReflectionError`] into [`crate::vulkan::Error`] and re-exports
//! [`ShaderLayout`].

pub use crate::reflect::ShaderLayout;
use crate::{
    reflect::{ReflectionError, compile_wgsl_to_spirv},
    vulkan::{Error, Result},
};

impl From<ReflectionError> for Error {
    fn from(err: ReflectionError) -> Self {
        match err {
            ReflectionError::ShaderCompilation(msg) => Self::ShaderCompilation(msg),
            ReflectionError::EntryPointNotFound { name } => Self::EntryPointNotFound { name },
            ReflectionError::AmbiguousEntryPoint { available } => {
                Self::AmbiguousEntryPoint { available }
            }
            ReflectionError::UnsupportedBindingGroup { group } => {
                Self::UnsupportedBindingGroup { group }
            }
            ReflectionError::UnsupportedResource { name, reason } => {
                Self::UnsupportedResource { name, reason }
            }
            ReflectionError::NonContiguousBindings { missing } => {
                Self::NonContiguousBindings { missing }
            }
            ReflectionError::Reflection(msg) => Self::Reflection(msg),
        }
    }
}

/// Compiles WGSL to SPIR-V and reflects the layout of the selected entry point.
///
/// Results are memoized on disk by [`crate::vulkan::spirv_cache`], so device-specialized
/// kernels that have no build-time SPIR-V cost one Naga compile per device and build.
///
/// # Errors
///
/// Returns an [`Error`] if WGSL parsing, validation, reflection, or SPIR-V emission fails.
pub fn compile_wgsl(source: &str, entry_point: Option<&str>) -> Result<(Vec<u32>, ShaderLayout)> {
    compile_wgsl_with_cache(&[], None, source, entry_point)
}

/// Like [`compile_wgsl`], but consults caller-provided `prebaked_tables` before the disk cache
/// (located at `spirv_cache_dir`, or the global default when `None`) and Naga compiler.
///
/// # Errors
///
/// Returns an [`Error`] if WGSL parsing, validation, reflection, or SPIR-V emission fails.
pub fn compile_wgsl_with_cache(
    prebaked_tables: &[&'static [crate::vulkan::spirv_cache::PrebakedSpirvEntry]],
    spirv_cache_dir: Option<&std::path::Path>,
    source: &str,
    entry_point: Option<&str>,
) -> Result<(Vec<u32>, ShaderLayout)> {
    crate::vulkan::spirv_cache::compile_cached_with_prebaked(
        prebaked_tables,
        spirv_cache_dir,
        source,
        entry_point,
        || {
            let (mut words, layout) =
                compile_wgsl_to_spirv(source, entry_point).map_err(Error::from)?;
            let changes = crate::spirv_sanitize::strip_workgroup_array_strides(&mut words)
                .map_err(|err| Error::ShaderCompilation(err.to_string()))?;
            if changes > 0 {
                tracing::trace!(
                    changes,
                    "stripped SPIR-V workgroup layout decorations during WGSL reflection compile"
                );
            }
            Ok((words, layout))
        },
    )
}

/// Compiles WGSL to SPIR-V and reflects the layout of the selected entry point, scoping on-disk
/// SPIR-V memoization to `context_cache_dir` (`<dir>/spirv`) when provided (`L184.E`).
///
/// # Errors
///
/// Returns an [`Error`] if WGSL parsing, validation, reflection, or SPIR-V emission fails.
pub fn compile_wgsl_in(
    context_cache_dir: Option<&std::path::Path>,
    source: &str,
    entry_point: Option<&str>,
) -> Result<(Vec<u32>, ShaderLayout)> {
    let spirv_dir = context_cache_dir
        .map(|ctx_dir| crate::vulkan::spirv_cache::cache_dir_for_context(Some(ctx_dir)));
    compile_wgsl_with_cache(&[], spirv_dir.as_deref(), source, entry_point)
}
