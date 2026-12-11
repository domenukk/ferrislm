//! Reflected shader binding metadata and runtime Rust-to-WGSL type compatibility verification.
//!
//! [`TypeLayout`] is built by `const` evaluation from Rust types, so it borrows `&'static` data.
//! Shader types are discovered at runtime by WGSL reflection (e.g. via `naga`) and therefore own
//! their children. [`ReflectedType::matches`] bridges the two so any [`crate::ComputeDevice`]
//! backend (`vulkan`, `wgpu`, etc.) can verify buffer layouts at bind/dispatch time.

/// Shader compile and reflection helpers.
/// Naga WGSL compilation, validation, reflection, and runtime invocation tracking.
pub mod compile;

use std::borrow::Cow;

#[cfg(feature = "spirv-compile")]
pub use compile::compile_wgsl_to_spirv;
pub use compile::{
    RUNTIME_NAGA_INVOCATIONS_TOTAL, ReflectionError, ShaderLayout,
    reset_runtime_naga_invocations_total, runtime_naga_invocations_total,
};
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub use compile::{
    parse_and_validate_wgsl, reflect_wgsl, reflect_wgsl_layout_cached,
    reflect_wgsl_layout_cached_in,
};

use crate::layout::{BindingType, Scalar, TypeLayout};

const ENABLE_SUBGROUPS_DIRECTIVE: &str = "enable subgroups;";
const ENABLE_SUBGROUPS_SPACES: &str = "                 ";
const ENABLE_PACKED_DOT4_DIRECTIVE: &str = "enable packed_4x8_integer_dot_product;";
const ENABLE_PACKED_DOT4_SPACES: &str = "                                      ";

const UNNAMED_BINDING: &str = "<unnamed>";
/// Host struct fields starting with this prefix are explicit alignment padding (for
/// example `_pad_scale: [f32; 3]` before a `vec3<f32>`) and have no shader member.
const PADDING_FIELD_PREFIX: char = '_';
const WGSL_VEC: &str = "vec";
const WGSL_MAT: &str = "mat";
const WGSL_ARRAY: &str = "array";
const WGSL_ATOMIC: &str = "atomic";
const SEPARATOR_FIELDS: &str = ", ";

/// Exact Naga capability mask permitted by the production Vulkan/WebGPU compute pipeline.
///
/// Shared between the Vulkan reflection layer (`gpu_compute::vulkan::reflect`) and host-only
/// shader matrix validation tests so tests validate under the exact capabilities available
/// in production rather than `naga::valid::Capabilities::all`.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub const PRODUCTION_CAPABILITIES: naga::valid::Capabilities =
    naga::valid::Capabilities::IMMEDIATES
        .union(naga::valid::Capabilities::SUBGROUP)
        .union(naga::valid::Capabilities::SUBGROUP_BARRIER)
        .union(naga::valid::Capabilities::SHADER_FLOAT16)
        .union(naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32);

/// Maximum push-constant block size in bytes guaranteed by the Vulkan minimum limit and
/// enforced by host shader validation.
pub const MAX_PUSH_CONSTANT_BYTES: usize = 128;

/// Reflected metadata extracted by `validate_wgsl_host` during host-only validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShaderReflection {
    /// Compute entry points declared in the shader module.
    pub entry_points: Vec<String>,
    /// Canonical `(group, binding)`-sorted resource bindings declared in the shader module.
    pub bindings: Vec<wgsl_tmpl::BindingSlot>,
    /// Number of resource bindings (`@group(..) @binding(..)`).
    pub binding_count: usize,
    /// Size in bytes of the `var<immediate>` / `var<push_constant>` block, if declared.
    pub push_constant_size: Option<usize>,
}

/// Parses and validates a WGSL compute shader on the host under [`PRODUCTION_CAPABILITIES`].
///
/// # Errors
///
/// Returns [`crate::DeviceError::CompilationFailed`] if Naga fails to parse or validate `source`.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub fn validate_wgsl_host(source: &str) -> crate::Result<HostShaderReflection> {
    let lowered = wgsl_tmpl::lower_dialect(source, wgsl_tmpl::TargetDialect::Vulkan).source;
    let (module, _info, push_constants) =
        parse_and_validate_wgsl(&lowered).map_err(|e| crate::DeviceError::CompilationFailed {
            id: crate::KernelId::new("validate_wgsl_host"),
            reason: e.to_string(),
        })?;

    let entry_points = module
        .entry_points
        .iter()
        .filter(|ep| ep.stage == naga::ShaderStage::Compute)
        .map(|ep| ep.name.clone())
        .collect();

    let mut bindings: Vec<wgsl_tmpl::BindingSlot> = module
        .global_variables
        .iter()
        .filter_map(|(_, var)| {
            let br = var.binding.as_ref()?;
            let access = match var.space {
                naga::AddressSpace::Uniform => wgsl_tmpl::BindingAccess::Uniform,
                naga::AddressSpace::Storage { access }
                    if access.contains(naga::StorageAccess::STORE) =>
                {
                    wgsl_tmpl::BindingAccess::StorageReadWrite
                }
                naga::AddressSpace::Handle => {
                    match module.types.get_handle(var.ty).map(|t| &t.inner) {
                        Ok(naga::TypeInner::Image {
                            class: naga::ImageClass::Storage { .. },
                            ..
                        }) => wgsl_tmpl::BindingAccess::StorageTexture,
                        Ok(naga::TypeInner::Image { .. }) => wgsl_tmpl::BindingAccess::Texture,
                        Ok(naga::TypeInner::Sampler { .. }) => wgsl_tmpl::BindingAccess::Sampler,
                        _ => wgsl_tmpl::BindingAccess::StorageRead,
                    }
                }
                _ => wgsl_tmpl::BindingAccess::StorageRead,
            };
            Some(wgsl_tmpl::BindingSlot {
                group: br.group,
                binding: br.binding,
                access,
            })
        })
        .collect();
    bindings.sort_by_key(|slot| (slot.group, slot.binding));
    let binding_count = bindings.len();

    let push_constant_size = push_constants.as_ref().and_then(ReflectedType::size);

    Ok(HostShaderReflection {
        entry_points,
        bindings,
        binding_count,
        push_constant_size,
    })
}

/// Strips `enable subgroups;` with matching-length whitespace for Naga's WGSL parser.
///
/// Naga's WGSL frontend does not yet support the standard `enable subgroups;`
/// directive (reporting "the `subgroups` enable-extension is not yet supported in Naga"),
/// even though Naga's IR validator and SPIR-V / backend emitters support subgroup
/// operations via `valid::Capabilities::SUBGROUP`.
///
/// This helper replaces `enable subgroups;` occurrences with exact matching-length whitespace
/// to preserve byte and line offsets for error diagnostics while allowing Naga to parse
/// and validate the compute shader.
#[must_use]
pub fn sanitize_wgsl_for_naga(source: &str) -> Cow<'_, str> {
    if !source.contains(ENABLE_SUBGROUPS_DIRECTIVE)
        && !source.contains(ENABLE_PACKED_DOT4_DIRECTIVE)
    {
        return Cow::Borrowed(source);
    }
    let mut sanitized = source.to_owned();
    while let Some(idx) = sanitized.find(ENABLE_SUBGROUPS_DIRECTIVE) {
        sanitized.replace_range(
            idx..idx.saturating_add(ENABLE_SUBGROUPS_DIRECTIVE.len()),
            ENABLE_SUBGROUPS_SPACES,
        );
    }
    while let Some(idx) = sanitized.find(ENABLE_PACKED_DOT4_DIRECTIVE) {
        sanitized.replace_range(
            idx..idx.saturating_add(ENABLE_PACKED_DOT4_DIRECTIVE.len()),
            ENABLE_PACKED_DOT4_SPACES,
        );
    }
    Cow::Owned(sanitized)
}

/// Sanitizes WGSL source for a browser WebGPU (`GPUDevice.createShaderModule` / Tint) target.
///
/// Unlike Naga's WGSL frontend, browser WebGPU (Chromium Dawn / Tint) natively supports and
/// strictly requires `enable subgroups;` whenever subgroup built-ins (`subgroupAdd`,
/// `subgroupShuffleXor`, `@builtin(subgroup_invocation_id)`) appear in the shader, as well as
/// `enable f16;`. This helper therefore preserves `enable subgroups;` and `enable f16;` while
/// replacing non-WebGPU directives (`enable packed_4x8_integer_dot_product;`) with
/// matching-length whitespace.
#[must_use]
pub fn sanitize_wgsl_for_webgpu_browser(source: &str) -> Cow<'_, str> {
    if !source.contains(ENABLE_PACKED_DOT4_DIRECTIVE) {
        return Cow::Borrowed(source);
    }
    let mut sanitized = source.to_owned();
    while let Some(idx) = sanitized.find(ENABLE_PACKED_DOT4_DIRECTIVE) {
        sanitized.replace_range(
            idx..idx.saturating_add(ENABLE_PACKED_DOT4_DIRECTIVE.len()),
            ENABLE_PACKED_DOT4_SPACES,
        );
    }
    Cow::Owned(sanitized)
}

/// A shader binding as declared in the WGSL source.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BindingInfo {
    /// The shader variable's name, used for name-checked dispatch and diagnostics.
    ///
    /// `None` when the module carries no name for the binding. WGSL always preserves
    /// names, so this only happens for hand-declared or stripped SPIR-V.
    pub name: Option<String>,
    /// Storage or uniform descriptor class.
    pub kind: BindingType,
    /// Whether this binding has write access (`var<storage, read_write>`).
    pub is_write: bool,
    /// The declared type, used to check the buffer bound to this slot.
    ///
    /// `None` when the layout was supplied by hand for raw SPIR-V rather than
    /// reflected. There is then nothing to check against, and the descriptor class is
    /// all that can be verified.
    pub ty: Option<ReflectedType>,
}

impl BindingInfo {
    /// The binding's name, or a placeholder, for use in error messages.
    #[must_use]
    pub fn described(&self) -> String {
        self.name
            .clone()
            .unwrap_or_else(|| UNNAMED_BINDING.to_owned())
    }
}

/// A shader type, in the same shape as [`TypeLayout`] but owned.
///
/// [`TypeLayout`] is built from `&'static` data because it is produced by `const`
/// evaluation on the Rust side. Reflected types are discovered at runtime, so they own
/// their children instead; [`ReflectedType::matches`] bridges the two.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ReflectedType {
    /// Scalar type (`f16`, `f32`, `u32`, `i32`).
    Scalar(Scalar),
    /// Atomic scalar (`atomic<u32>`, `atomic<i32>`).
    Atomic(Scalar),
    /// Fixed-size vector (`vec2<T>`, `vec3<T>`, `vec4<T>`).
    Vector {
        /// Number of components (`2..=4`).
        components: u8,
        /// Element scalar type.
        scalar: Scalar,
    },
    /// Column-major matrix (`matCxR<T>`).
    Matrix {
        /// Number of columns (`2..=4`).
        columns: u8,
        /// Number of rows (`2..=4`).
        rows: u8,
        /// Element scalar type.
        scalar: Scalar,
        /// Byte stride between adjacent columns.
        column_stride: usize,
    },
    /// Fixed-size or runtime-sized array (`array<T, N>` or `array<T>`).
    Array {
        /// Element type.
        element: Box<Self>,
        /// Optional static element count (`None` for runtime-sized storage arrays).
        len: Option<usize>,
        /// Byte stride between elements.
        stride: usize,
    },
    /// Composite struct type (`struct Name { ... }`).
    Struct {
        /// WGSL struct identifier.
        name: String,
        /// Struct members in declaration order with byte offsets.
        members: Vec<ReflectedMember>,
        /// Total byte size including trailing alignment padding.
        size: usize,
    },
}

/// One field of a reflected struct.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReflectedMember {
    /// Member identifier in WGSL.
    pub name: String,
    /// Byte offset from the start of the enclosing struct.
    pub offset: usize,
    /// Reflected member type.
    pub ty: ReflectedType,
}

impl ReflectedType {
    /// Total size in bytes, or `None` for a runtime-sized array or overflowing product.
    #[must_use]
    pub fn size(&self) -> Option<usize> {
        match self {
            Self::Scalar(scalar) | Self::Atomic(scalar) => Some(scalar.width),
            Self::Vector { components, scalar } => {
                usize::from(*components).checked_mul(scalar.width)
            }
            Self::Matrix {
                columns,
                column_stride,
                ..
            } => usize::from(*columns).checked_mul(*column_stride),
            Self::Array {
                len: Some(len),
                stride,
                ..
            } => len.checked_mul(*stride),
            Self::Array { len: None, .. } => None,
            Self::Struct { size, .. } => Some(*size),
        }
    }

    /// Returns `true` if a Rust value laid out as `rust` can be bound to this type.
    ///
    /// For structs, every shader member must have a host field at the same offset with a
    /// matching type, and every host field must either mirror a shader member or be
    /// explicit padding named with a leading underscore (`_`). A same-sized struct whose
    /// fields sit at C offsets rather than WGSL offsets is therefore rejected.
    #[must_use]
    pub fn matches(&self, rust: &TypeLayout) -> bool {
        match (self, rust) {
            (
                Self::Scalar(shader) | Self::Atomic(shader),
                TypeLayout::Scalar(host) | TypeLayout::Atomic(host),
            ) => shader == host,

            (
                Self::Vector {
                    components: shader_components,
                    scalar: shader_scalar,
                },
                TypeLayout::Vector {
                    components: host_components,
                    scalar: host_scalar,
                },
            ) => shader_components == host_components && shader_scalar == host_scalar,

            // `vecN<T>` and `[T; N]` are byte-identical, and `[T; N]` is the only way
            // to spell a vector in plain Rust.
            (
                Self::Vector { components, scalar },
                TypeLayout::Array {
                    element,
                    len: Some(len),
                    stride,
                },
            ) => {
                usize::from(*components) == *len
                    && *stride == scalar.width
                    && matches!(
                        element,
                        TypeLayout::Scalar(host) | TypeLayout::Atomic(host) if host == scalar
                    )
            }

            (
                Self::Matrix {
                    columns: shader_columns,
                    rows: shader_rows,
                    scalar: shader_scalar,
                    column_stride: shader_stride,
                },
                TypeLayout::Matrix {
                    columns: host_columns,
                    rows: host_rows,
                    scalar: host_scalar,
                    column_stride: host_stride,
                },
            ) => {
                shader_columns == host_columns
                    && shader_rows == host_rows
                    && shader_scalar == host_scalar
                    && shader_stride == host_stride
            }

            (
                Self::Matrix {
                    columns: shader_columns,
                    rows: shader_rows,
                    scalar: shader_scalar,
                    column_stride: shader_stride,
                },
                TypeLayout::Array {
                    element,
                    len: Some(outer_len),
                    stride: outer_stride,
                },
            ) => match element {
                // `[[T; R]; C]` where each column stride matches WGSL `column_stride`.
                TypeLayout::Array {
                    element: inner_element,
                    len: Some(inner_len),
                    stride: inner_stride,
                } => {
                    usize::from(*shader_columns) == *outer_len
                        && usize::from(*shader_rows) == *inner_len
                        && *outer_stride == *shader_stride
                        && *inner_stride == shader_scalar.width
                        && matches!(inner_element, TypeLayout::Scalar(host) if host == shader_scalar)
                }
                // `[T; C * R]` when columns are tightly packed (`column_stride == R * width`, e.g. `mat4x4<f32>`).
                TypeLayout::Scalar(host) => {
                    host == shader_scalar
                        && *outer_stride == shader_scalar.width
                        && usize::from(*shader_rows)
                            .checked_mul(shader_scalar.width)
                            .is_some_and(|expected| expected == *shader_stride)
                        && usize::from(*shader_columns)
                            .checked_mul(usize::from(*shader_rows))
                            .is_some_and(|expected| expected == *outer_len)
                }
                _ => false,
            },

            (
                Self::Array {
                    element: shader_element,
                    len: shader_len,
                    stride: shader_stride,
                },
                TypeLayout::Array {
                    element: host_element,
                    len: host_len,
                    stride: host_stride,
                },
            ) => {
                shader_stride == host_stride
                    && shader_len.is_none_or(|len| *host_len == Some(len))
                    && shader_element.matches(host_element)
            }

            (
                Self::Struct {
                    members: shader_members,
                    size: shader_size,
                    ..
                },
                TypeLayout::Struct {
                    members: host_members,
                    size: host_size,
                    ..
                },
            ) => {
                shader_size == host_size
                    && shader_members.iter().all(|shader| {
                        host_members
                            .iter()
                            .find(|host| host.offset == shader.offset)
                            .is_some_and(|host| shader.ty.matches(host.ty))
                    })
                    && host_members.iter().all(|host| {
                        host.name.starts_with(PADDING_FIELD_PREFIX)
                            || shader_members
                                .iter()
                                .any(|shader| shader.offset == host.offset)
                    })
            }

            _ => false,
        }
    }

    /// A short WGSL-flavoured description, for error messages.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Scalar(scalar) => scalar.wgsl_name(),
            Self::Atomic(scalar) => format!("{WGSL_ATOMIC}<{}>", scalar.wgsl_name()),
            Self::Vector { components, scalar } => {
                format!("{WGSL_VEC}{components}<{}>", scalar.wgsl_name())
            }
            Self::Matrix {
                columns,
                rows,
                scalar,
                ..
            } => format!("{WGSL_MAT}{columns}x{rows}<{}>", scalar.wgsl_name()),
            Self::Array {
                element,
                len: Some(len),
                ..
            } => format!("{WGSL_ARRAY}<{}, {len}>", element.describe()),
            Self::Array {
                element, len: None, ..
            } => format!("{WGSL_ARRAY}<{}>", element.describe()),
            Self::Struct { name, .. } => name.clone(),
        }
    }

    /// Like [`ReflectedType::describe`], but spells out a struct's field offsets.
    #[must_use]
    pub fn describe_fields(&self) -> String {
        let Self::Struct {
            name,
            members,
            size,
        } = self
        else {
            return self.describe();
        };
        let fields: Vec<String> = members
            .iter()
            .map(|m| format!("{}: {} @{}", m.name, m.ty.describe(), m.offset))
            .collect();
        format!(
            "{name} {{ {} }} ({size} bytes)",
            fields.join(SEPARATOR_FIELDS)
        )
    }

    /// The element type of an array binding, or the type itself for a non-array.
    #[must_use]
    pub fn element(&self) -> &Self {
        match self {
            Self::Array { element, .. } => element,
            other => other,
        }
    }

    /// Minimum number of elements a buffer must hold to satisfy this binding.
    #[must_use]
    pub const fn required_elements(&self) -> Option<usize> {
        match self {
            Self::Array { len, .. } => *len,
            _ => Some(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_wgsl_for_webgpu_browser_preserves_subgroups_and_f16() {
        let src = concat!(
            "enable subgroups;\nenable f16;\nenable packed_4x8_integer_dot_product;\n@",
            "compute @",
            "workgroup_size(64) fn main(@builtin(subgroup_invocation_id) lane: u32) {}"
        );
        let webgpu_sanitized = sanitize_wgsl_for_webgpu_browser(src);
        assert!(webgpu_sanitized.contains("enable subgroups;"));
        assert!(webgpu_sanitized.contains("enable f16;"));
        assert!(!webgpu_sanitized.contains("enable packed_4x8_integer_dot_product;"));
        assert_eq!(webgpu_sanitized.len(), src.len());

        let naga_sanitized = sanitize_wgsl_for_naga(src);
        assert!(!naga_sanitized.contains("enable subgroups;"));
        assert!(naga_sanitized.contains("enable f16;"));
        assert!(!naga_sanitized.contains("enable packed_4x8_integer_dot_product;"));
        assert_eq!(naga_sanitized.len(), src.len());
    }
}
