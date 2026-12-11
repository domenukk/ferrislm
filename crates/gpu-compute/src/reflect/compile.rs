use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
use naga::{AddressSpace, ShaderStage, valid};

use crate::reflect::{BindingInfo, ReflectedType};
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
use crate::{
    layout::{BindingType, Scalar, ScalarKind},
    reflect::{PRODUCTION_CAPABILITIES, ReflectedMember, sanitize_wgsl_for_naga},
};

/// Global metric tracking total runtime Naga WGSL parse/validation invocations (`L153.H.2`).
pub static RUNTIME_NAGA_INVOCATIONS_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Returns the total number of runtime Naga WGSL parsing and validation invocations (`L153.H.2`).
#[must_use]
pub fn runtime_naga_invocations_total() -> u64 {
    RUNTIME_NAGA_INVOCATIONS_TOTAL.load(Ordering::Acquire)
}

/// Resets the runtime Naga invocation counter (`L153.H.2`).
pub fn reset_runtime_naga_invocations_total() {
    RUNTIME_NAGA_INVOCATIONS_TOTAL.store(0, Ordering::Release);
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const DEFAULT_ENTRY_POINT_NAME: &str = "main";
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const UNNAMED_ITEM: &str = "<unnamed>";
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const ANONYMOUS_STRUCT: &str = "<anonymous>";
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const ANY_COMPUTE_ENTRY_POINT: &str = "<any compute entry point>";

/// Complete reflected layout of a WGSL compute shader entry point.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShaderLayout {
    /// Canonical `@group(0) @binding(0..N)` descriptors in binding order.
    pub bindings: Vec<BindingInfo>,
    /// Optional push-constant (`var<immediate>`) type layout.
    pub push_constants: Option<ReflectedType>,
    /// Compute entry point `@workgroup_size(x, y, z)`.
    pub workgroup_size: [u32; 3],
    /// Resolved compute entry point function name.
    pub entry_point: String,
}

/// Errors produced during WGSL parsing, validation, or AST reflection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReflectionError {
    /// Naga failed to parse, validate, or emit the shader module.
    ShaderCompilation(String),
    /// The requested compute entry point was not found in the module.
    EntryPointNotFound {
        /// Name of the missing entry point.
        name: String,
    },
    /// Multiple compute entry points exist and none was specified.
    AmbiguousEntryPoint {
        /// Names of all compute entry points found in the module.
        available: Vec<String>,
    },
    /// A resource was declared in a binding group other than group 0.
    UnsupportedBindingGroup {
        /// Group index declared on the global variable.
        group: u32,
    },
    /// A shader resource or type cannot be bound or matched against a host Rust type.
    UnsupportedResource {
        /// Name of the unsupported binding or type context.
        name: String,
        /// Human-readable explanation.
        reason: String,
    },
    /// Group 0 bindings have a gap or duplicate at `missing`.
    NonContiguousBindings {
        /// First missing binding index in `0..N`.
        missing: u32,
    },
    /// More than one `var<immediate>` / push-constant block was declared.
    Reflection(String),
}

impl core::fmt::Display for ReflectionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ShaderCompilation(msg) | Self::Reflection(msg) => f.write_str(msg),
            Self::EntryPointNotFound { name } => {
                write!(f, "compute entry point `{name}` not found in shader")
            }
            Self::AmbiguousEntryPoint { available } => write!(
                f,
                "multiple compute entry points found ({}); specify one explicitly",
                available.join(", ")
            ),
            Self::UnsupportedBindingGroup { group } => {
                write!(f, "binding group {group} is not supported")
            }
            Self::UnsupportedResource { name, reason } => {
                write!(f, "unsupported shader resource `{name}`: {reason}")
            }
            Self::NonContiguousBindings { missing } => {
                write!(
                    f,
                    "non-contiguous group 0 bindings: missing binding {missing}"
                )
            }
        }
    }
}

impl std::error::Error for ReflectionError {}

/// Parses a WGSL module, validates it under [`PRODUCTION_CAPABILITIES`], and reflects its push constants.
///
/// Does not require a compute entry point, making it usable for both standalone compute
/// shaders and library modules (such as `complex.tmpl.wgsl`).
///
/// # Errors
///
/// Returns [`ReflectionError`] if Naga parsing, capability validation, or push-constant reflection fails.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub fn parse_and_validate_wgsl(
    source: &str,
) -> Result<(naga::Module, valid::ModuleInfo, Option<ReflectedType>), ReflectionError> {
    let count = RUNTIME_NAGA_INVOCATIONS_TOTAL.fetch_add(1, Ordering::Relaxed);
    tracing::trace!(
        invocation = count,
        source_bytes = source.len(),
        "naga WGSL parse/validate"
    );
    let sanitized_source = sanitize_wgsl_for_naga(source);
    let module = naga::front::wgsl::parse_str(&sanitized_source)
        .map_err(|e| ReflectionError::ShaderCompilation(e.emit_to_string(&sanitized_source)))?;

    let mut validator =
        valid::Validator::new(valid::ValidationFlags::all(), PRODUCTION_CAPABILITIES);
    let info = validator
        .validate(&module)
        .map_err(|e| ReflectionError::ShaderCompilation(e.emit_to_string(&sanitized_source)))?;

    let push_constants = reflect_push_constants(&module)?;
    Ok((module, info, push_constants))
}

/// Parses, validates under [`PRODUCTION_CAPABILITIES`], and reflects a WGSL compute shader.
///
/// When `allow_group_1_uniform` is `true` (used by the WebGPU backend where `wgsl-tmpl` lowers
/// `var<push_constant>` to a group 1 binding 0 `var<uniform>`), group 1 uniform bindings
/// are permitted alongside group 0 storage/uniform bindings, and requesting the default
/// `"main"` entry point falls back to the sole compute entry point when the shader names its
/// entry point after the kernel.
///
/// # Errors
///
/// Returns [`ReflectionError`] if Naga parsing, capability validation, entry-point selection,
/// or binding/type reflection fails.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub fn reflect_wgsl(
    source: &str,
    entry_point: Option<&str>,
    allow_group_1_uniform: bool,
) -> Result<(naga::Module, valid::ModuleInfo, ShaderLayout), ReflectionError> {
    let (module, info, push_constants) = parse_and_validate_wgsl(source)?;

    let compute: Vec<&naga::EntryPoint> = module
        .entry_points
        .iter()
        .filter(|ep| ep.stage == ShaderStage::Compute)
        .collect();

    let selected = match entry_point {
        Some(name) => compute
            .iter()
            .find(|ep| ep.name == name)
            .or_else(|| {
                if allow_group_1_uniform && name == DEFAULT_ENTRY_POINT_NAME {
                    compute.first()
                } else {
                    None
                }
            })
            .ok_or_else(|| ReflectionError::EntryPointNotFound {
                name: name.to_owned(),
            })?,
        None => match compute.as_slice() {
            [] => {
                return Err(ReflectionError::EntryPointNotFound {
                    name: ANY_COMPUTE_ENTRY_POINT.to_owned(),
                });
            }
            [only] => only,
            many => {
                return Err(ReflectionError::AmbiguousEntryPoint {
                    available: many.iter().map(|ep| ep.name.clone()).collect(),
                });
            }
        },
    };

    let layout = ShaderLayout {
        bindings: reflect_bindings(&module, allow_group_1_uniform)?,
        push_constants,
        workgroup_size: selected.workgroup_size,
        entry_point: selected.name.clone(),
    };

    Ok((module, info, layout))
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const LAYOUT_CACHE_FORMAT_VERSION: u32 = 2;
#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
const LAYOUT_CACHE_MAGIC: [u8; 8] = *b"GPU_LYTC";
#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
const LAYOUT_CACHE_HEADER_BYTES: usize = 8 + 4 + 32;
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const ENV_DISABLE_LAYOUT_CACHE: &str = "GPU_COMPUTE_DISABLE_SPIRV_CACHE";
/// Upper bound on in-memory WGSL reflection layouts retained to avoid unbounded RSS growth.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const MAX_MEMORY_LAYOUT_CACHE_ENTRIES: usize = 2_048;

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
struct BoundedLayoutCache {
    map: std::collections::BTreeMap<[u8; 32], ShaderLayout>,
    order: std::collections::VecDeque<[u8; 32]>,
    capacity: usize,
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
impl BoundedLayoutCache {
    const fn new(capacity: usize) -> Self {
        Self {
            map: std::collections::BTreeMap::new(),
            order: std::collections::VecDeque::new(),
            capacity,
        }
    }

    fn get(&self, key: &[u8; 32]) -> Option<ShaderLayout> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: [u8; 32], layout: ShaderLayout) {
        if self.capacity == 0 {
            return;
        }
        if let Some(slot) = self.map.get_mut(&key) {
            *slot = layout;
            return;
        }
        while self.map.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }
        self.map.insert(key, layout);
        self.order.push_back(key);
    }
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
static MEMORY_LAYOUT_CACHE: std::sync::OnceLock<std::sync::Mutex<BoundedLayoutCache>> =
    std::sync::OnceLock::new();

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn layout_cache_enabled() -> bool {
    !std::env::var(ENV_DISABLE_LAYOUT_CACHE)
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn compute_layout_cache_key(
    source: &str,
    entry_point: Option<&str>,
    allow_group_1_uniform: bool,
) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&LAYOUT_CACHE_FORMAT_VERSION.to_le_bytes());
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(&[u8::from(allow_group_1_uniform)]);
    match entry_point {
        None => {
            hasher.update(&[0u8]);
        }
        Some(name) => {
            hasher.update(&[1u8]);
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
        }
    }
    hasher.update(&(source.len() as u64).to_le_bytes());
    hasher.update(source.as_bytes());
    hasher.finalize()
}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
const DIR_WGSL_LAYOUT: &str = "wgsl_layout";

#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
fn resolve_layout_disk_cache_path(
    cache_dir_override: Option<&std::path::Path>,
    key: &blake3::Hash,
) -> std::path::PathBuf {
    let filename = format!("wgsl_layout_{}.bin", key.to_hex());
    if let Some(dir) = cache_dir_override {
        return dir.join(DIR_WGSL_LAYOUT).join(filename);
    }
    #[cfg(feature = "vulkan")]
    if let Some(dir) = crate::vulkan::spirv_cache::dir_override() {
        return dir.join(filename);
    }
    crate::cache_fs::resolve_cache_dir()
        .join(DIR_WGSL_LAYOUT)
        .join(filename)
}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
fn load_layout_from_disk(
    cache_dir_override: Option<&std::path::Path>,
    key: &blake3::Hash,
) -> Option<ShaderLayout> {
    let path = resolve_layout_disk_cache_path(cache_dir_override, key);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(err) => {
            tracing::trace!(?err, "wgsl_layout disk cache miss");
            return None;
        }
    };
    if bytes.get(..LAYOUT_CACHE_MAGIC.len())? != LAYOUT_CACHE_MAGIC {
        return None;
    }
    let &[v0, v1, v2, v3] = bytes.get(8..12)? else {
        return None;
    };
    let ver_bytes = [v0, v1, v2, v3];
    if u32::from_le_bytes(ver_bytes) != LAYOUT_CACHE_FORMAT_VERSION {
        return None;
    }
    let expected_hash = bytes.get(12..LAYOUT_CACHE_HEADER_BYTES)?;
    let payload = bytes.get(LAYOUT_CACHE_HEADER_BYTES..)?;
    if blake3::hash(payload).as_bytes().as_slice() != expected_hash {
        return None;
    }
    match serde_json::from_slice(payload) {
        Ok(layout) => Some(layout),
        Err(err) => {
            tracing::debug!(?err, "corrupted wgsl_layout cache entry");
            None
        }
    }
}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
fn store_layout_to_disk(
    cache_dir_override: Option<&std::path::Path>,
    key: &blake3::Hash,
    layout: &ShaderLayout,
) {
    let path = resolve_layout_disk_cache_path(cache_dir_override, key);
    let Ok(payload) = serde_json::to_vec(layout) else {
        return;
    };
    let mut blob = Vec::with_capacity(LAYOUT_CACHE_HEADER_BYTES.saturating_add(payload.len()));
    blob.extend_from_slice(&LAYOUT_CACHE_MAGIC);
    blob.extend_from_slice(&LAYOUT_CACHE_FORMAT_VERSION.to_le_bytes());
    blob.extend_from_slice(blake3::hash(&payload).as_bytes());
    blob.extend_from_slice(&payload);
    if let Err(err) = crate::cache_fs::atomic_write_file(&path, &blob, false) {
        tracing::trace!(?err, path = %path.display(), "failed to persist wgsl_layout cache entry");
    }
}

/// Reflects a WGSL compute shader into a [`ShaderLayout`], consulting in-memory and disk caches.
///
/// Warm launches on WGPU (`Metal`/`Vulkan`/`DX12`/`WebGPU`) skip redundant Naga parsing and validation.
///
/// # Errors
///
/// Returns [`ReflectionError`] if the cache misses and Naga parsing, validation, or reflection fails.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub fn reflect_wgsl_layout_cached(
    source: &str,
    entry_point: Option<&str>,
    allow_group_1_uniform: bool,
) -> Result<ShaderLayout, ReflectionError> {
    reflect_wgsl_layout_cached_in(None, source, entry_point, allow_group_1_uniform)
}

/// Reflects a WGSL compute shader into a [`ShaderLayout`], consulting in-memory and per-context
/// (`cache_dir_override`) or default disk caches (`L184.E`).
///
/// # Errors
///
/// Returns [`ReflectionError`] if the cache misses and Naga parsing, validation, or reflection fails.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
pub fn reflect_wgsl_layout_cached_in(
    cache_dir_override: Option<&std::path::Path>,
    source: &str,
    entry_point: Option<&str>,
    allow_group_1_uniform: bool,
) -> Result<ShaderLayout, ReflectionError> {
    #[cfg(target_arch = "wasm32")]
    let () = {
        if let Some(dir) = cache_dir_override {
            tracing::trace!(?dir, "disk layout cache override unused on wasm32");
        }
    };
    if !layout_cache_enabled() {
        return reflect_wgsl(source, entry_point, allow_group_1_uniform)
            .map(|(_m, _i, layout)| layout);
    }
    let key = compute_layout_cache_key(source, entry_point, allow_group_1_uniform);
    let key_bytes = *key.as_bytes();
    let mem_cache = MEMORY_LAYOUT_CACHE.get_or_init(|| {
        std::sync::Mutex::new(BoundedLayoutCache::new(MAX_MEMORY_LAYOUT_CACHE_ENTRIES))
    });
    if cache_dir_override.is_none() {
        let cached_hit = mem_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key_bytes);
        if let Some(hit) = cached_hit {
            return Ok(hit);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(disk_hit) = load_layout_from_disk(cache_dir_override, &key) {
        mem_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key_bytes, disk_hit.clone());
        return Ok(disk_hit);
    }
    let (_module, _info, layout) = reflect_wgsl(source, entry_point, allow_group_1_uniform)?;
    #[cfg(not(target_arch = "wasm32"))]
    store_layout_to_disk(cache_dir_override, &key, &layout);
    mem_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key_bytes, layout.clone());
    Ok(layout)
}

/// Compiles WGSL to SPIR-V 1.3 words and reflects the layout of the selected compute entry point.
///
/// # Errors
///
/// Returns [`ReflectionError`] if WGSL reflection or Naga SPIR-V emission fails.
#[cfg(feature = "spirv-compile")]
pub fn compile_wgsl_to_spirv(
    source: &str,
    entry_point: Option<&str>,
) -> Result<(Vec<u32>, ShaderLayout), ReflectionError> {
    let (module, info, layout) = reflect_wgsl(source, entry_point, false)?;

    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::empty(),
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: false,
        ..Default::default()
    };
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: ShaderStage::Compute,
        entry_point: layout.entry_point.clone(),
    };
    let mut words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options))
        .map_err(|e| ReflectionError::ShaderCompilation(e.to_string()))?;
    let _stripped = wgsl_tmpl::build_support::strip_non_explicit_spirv_array_strides(&mut words);

    Ok((words, layout))
}

/// Maps every `@group(0) @binding(n)` variable onto a descriptor slot.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn reflect_bindings(
    module: &naga::Module,
    allow_group_1_uniform: bool,
) -> Result<Vec<BindingInfo>, ReflectionError> {
    let mut slots: Vec<(u32, BindingInfo)> = Vec::new();

    for (_, var) in module.global_variables.iter() {
        let Some(resource) = &var.binding else {
            continue;
        };
        if resource.group != 0 {
            if allow_group_1_uniform && resource.group == 1 {
                continue;
            }
            return Err(ReflectionError::UnsupportedBindingGroup {
                group: resource.group,
            });
        }

        let name = var.name.clone();
        let described = name.clone().unwrap_or_else(|| UNNAMED_ITEM.to_owned());
        let (kind, is_write, ty) = match var.space {
            AddressSpace::Storage { access } => (
                BindingType::Storage,
                access.contains(naga::StorageAccess::STORE),
                Some(reflect_type(module, var.ty, &described)?),
            ),
            AddressSpace::Uniform => (
                BindingType::Uniform,
                false,
                Some(reflect_type(module, var.ty, &described)?),
            ),
            AddressSpace::Handle => match &module.types[var.ty].inner {
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D2,
                    arrayed: false,
                    class: naga::ImageClass::Storage { access, .. },
                } => (
                    BindingType::StorageImage2D,
                    access.contains(naga::StorageAccess::STORE),
                    None,
                ),
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D2,
                    arrayed: false,
                    class: naga::ImageClass::Sampled { multi: false, .. },
                } => (BindingType::SampledImage2D, false, None),
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D3,
                    arrayed: false,
                    class: naga::ImageClass::Sampled { multi: false, .. },
                } => (BindingType::SampledImage3D, false, None),
                naga::TypeInner::Sampler { .. } => (BindingType::Sampler, false, None),
                other_handle => {
                    return Err(ReflectionError::UnsupportedResource {
                        name: described,
                        reason: format!(
                            "handle type {other_handle:?} is not supported; supported handles are texture_storage_2d, texture_2d<f32>, texture_3d<f32>, and sampler"
                        ),
                    });
                }
            },
            other => {
                return Err(ReflectionError::UnsupportedResource {
                    name: described,
                    reason: format!("address space {other:?} cannot be bound to a descriptor"),
                });
            }
        };

        slots.push((
            resource.binding,
            BindingInfo {
                name,
                kind,
                is_write,
                ty,
            },
        ));
    }

    slots.sort_unstable_by_key(|(binding, _)| *binding);
    slots
        .into_iter()
        .zip(0u32..)
        .map(|((binding, info), expected)| {
            if binding == expected {
                Ok(info)
            } else {
                Err(ReflectionError::NonContiguousBindings { missing: expected })
            }
        })
        .collect()
}

/// Returns the shader's push constant block, or `None` if it declares none.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn reflect_push_constants(module: &naga::Module) -> Result<Option<ReflectedType>, ReflectionError> {
    let mut block: Option<(String, ReflectedType)> = None;

    for (_, var) in module.global_variables.iter() {
        if var.space != AddressSpace::Immediate {
            continue;
        }
        let name = var.name.clone().unwrap_or_else(|| UNNAMED_ITEM.to_owned());
        let ty = reflect_type(module, var.ty, &name)?;

        if let Some((first, _)) = &block {
            return Err(ReflectionError::Reflection(format!(
                "a shader may declare at most one push constant block, \
                 but both `{first}` and `{name}` were found"
            )));
        }
        block = Some((name, ty));
    }

    Ok(block.map(|(_, ty)| ty))
}

/// Converts a `naga` type into [`ReflectedType`].
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn reflect_type(
    module: &naga::Module,
    handle: naga::Handle<naga::Type>,
    context: &str,
) -> Result<ReflectedType, ReflectionError> {
    let ty = &module.types[handle];
    let unsupported = |what: &str| ReflectionError::UnsupportedResource {
        name: context.to_owned(),
        reason: format!("{what} cannot be matched against a Rust type"),
    };

    match &ty.inner {
        naga::TypeInner::Scalar(scalar) => {
            Ok(ReflectedType::Scalar(convert_scalar(*scalar, context)?))
        }
        naga::TypeInner::Vector { size, scalar } => Ok(ReflectedType::Vector {
            components: vector_size(*size),
            scalar: convert_scalar(*scalar, context)?,
        }),
        naga::TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let scalar = convert_scalar(*scalar, context)?;
            Ok(ReflectedType::Matrix {
                columns: vector_size(*columns),
                rows: vector_size(*rows),
                scalar,
                column_stride: column_alignment(vector_size(*rows)) * scalar.width,
            })
        }
        naga::TypeInner::Array { base, size, stride } => {
            let len = match size {
                naga::ArraySize::Constant(len) => {
                    Some(usize::try_from(len.get()).map_err(|_err| {
                        unsupported("an array longer than the host address space")
                    })?)
                }
                naga::ArraySize::Dynamic => None,
                naga::ArraySize::Pending(_) => {
                    return Err(unsupported("an array size that is still unevaluated"));
                }
            };
            Ok(ReflectedType::Array {
                element: Box::new(reflect_type(module, *base, context)?),
                len,
                stride: widen(*stride, context)?,
            })
        }
        naga::TypeInner::Struct { members, span } => Ok(ReflectedType::Struct {
            name: ty
                .name
                .clone()
                .unwrap_or_else(|| ANONYMOUS_STRUCT.to_owned()),
            members: members
                .iter()
                .map(|member| {
                    Ok(ReflectedMember {
                        name: member
                            .name
                            .clone()
                            .unwrap_or_else(|| UNNAMED_ITEM.to_owned()),
                        offset: widen(member.offset, context)?,
                        ty: reflect_type(module, member.ty, context)?,
                    })
                })
                .collect::<Result<Vec<_>, ReflectionError>>()?,
            size: widen(*span, context)?,
        }),
        naga::TypeInner::Atomic(scalar) => {
            Ok(ReflectedType::Atomic(convert_scalar(*scalar, context)?))
        }
        other => Err(unsupported(&format!("type {other:?}"))),
    }
}

/// Converts a `naga` scalar, rejecting kinds that are not host-shareable.
#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn convert_scalar(scalar: naga::Scalar, context: &str) -> Result<Scalar, ReflectionError> {
    let kind = match scalar.kind {
        naga::ScalarKind::Sint => ScalarKind::Sint,
        naga::ScalarKind::Uint => ScalarKind::Uint,
        naga::ScalarKind::Float => ScalarKind::Float,
        naga::ScalarKind::Bool => {
            return Err(ReflectionError::UnsupportedResource {
                name: context.to_owned(),
                reason: "WGSL `bool` is not host-shareable, so it cannot appear in a \
                         buffer or push constant block"
                    .to_owned(),
            });
        }
        other => {
            return Err(ReflectionError::UnsupportedResource {
                name: context.to_owned(),
                reason: format!(
                    "scalar kind {other:?} is an abstract type and should not survive \
                     validation"
                ),
            });
        }
    };
    Ok(Scalar {
        kind,
        width: usize::from(scalar.width),
    })
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const fn vector_size(size: naga::VectorSize) -> u8 {
    match size {
        naga::VectorSize::Bi => 2,
        naga::VectorSize::Tri => 3,
        naga::VectorSize::Quad => 4,
    }
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
const fn column_alignment(rows: u8) -> usize {
    match rows {
        2 => 2,
        _ => 4,
    }
}

#[cfg(any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile"))]
fn widen(value: u32, context: &str) -> Result<usize, ReflectionError> {
    usize::try_from(value).map_err(|_err| ReflectionError::UnsupportedResource {
        name: context.to_owned(),
        reason: format!("a byte offset or size of {value} does not fit in a host pointer"),
    })
}

#[cfg(all(
    test,
    any(feature = "wgsl", feature = "wgpu", feature = "spirv-compile")
))]
mod tests {
    use super::{
        BoundedLayoutCache, ReflectionError, ShaderLayout, compute_layout_cache_key,
        parse_and_validate_wgsl, reflect_wgsl,
    };

    const COMMON_SHADER: &str = include_str!("../../tests/shaders/common.tmpl.wgsl");
    const GROUP_ONE_SHADER: &str = include_str!("../../tests/shaders/binding_group_one.tmpl.wgsl");
    const INCREMENT_SHADER: &str = include_str!("../../tests/shaders/increment.tmpl.wgsl");

    #[test]
    fn parse_and_validate_wgsl_accepts_library_without_compute_entry_point() {
        let (module, _info, push) =
            parse_and_validate_wgsl(COMMON_SHADER).expect("library module should validate");
        assert!(module.entry_points.is_empty());
        assert!(push.is_none());
        let err = reflect_wgsl(COMMON_SHADER, None, false)
            .expect_err("must reject missing compute entry");
        assert!(matches!(err, ReflectionError::EntryPointNotFound { .. }));
    }

    #[test]
    fn reflect_wgsl_enforces_group_zero_when_group_one_disallowed() {
        let vk_err = reflect_wgsl(GROUP_ONE_SHADER, Some("main"), false)
            .expect_err("group 0 only mode must reject group 1");
        assert!(matches!(
            vk_err,
            ReflectionError::UnsupportedBindingGroup { group: 1 }
        ));
    }

    #[cfg(feature = "spirv-compile")]
    #[test]
    fn compile_wgsl_to_spirv_emits_valid_spirv_header_and_layout() {
        let (words, layout) = super::compile_wgsl_to_spirv(INCREMENT_SHADER, Some("main"))
            .expect("increment WGSL should compile to SPIR-V");
        assert_eq!(layout.entry_point, "main");
        assert_eq!(layout.workgroup_size, [32, 1, 1]);
        assert_eq!(layout.bindings.len(), 1);
        assert_eq!(words.first().copied(), Some(0x0723_0203));
    }

    #[test]
    fn reflect_wgsl_layout_cached_avoids_redundant_naga_parse_on_warm_hit() {
        let first = super::reflect_wgsl_layout_cached(INCREMENT_SHADER, Some("main"), true)
            .expect("cold reflection must succeed");
        let before = super::runtime_naga_invocations_total();
        let second = super::reflect_wgsl_layout_cached(INCREMENT_SHADER, Some("main"), true)
            .expect("warm reflection must succeed");
        let after = super::runtime_naga_invocations_total();
        assert_eq!(first, second);
        assert_eq!(before, after, "warm layout cache hit must not invoke Naga");
    }

    #[test]
    fn layout_cache_key_distinguishes_none_from_empty_entry_point() {
        let k_none = compute_layout_cache_key(INCREMENT_SHADER, None, false);
        let k_empty = compute_layout_cache_key(INCREMENT_SHADER, Some(""), false);
        assert_ne!(k_none, k_empty);
    }

    #[test]
    fn bounded_layout_cache_evicts_oldest_entries_at_capacity() {
        let mut cache = BoundedLayoutCache::new(2);
        let mk = |name: &str| ShaderLayout {
            bindings: Vec::new(),
            push_constants: None,
            workgroup_size: [1, 1, 1],
            entry_point: name.to_owned(),
        };
        cache.insert([1u8; 32], mk("a"));
        cache.insert([2u8; 32], mk("b"));
        cache.insert([3u8; 32], mk("c"));
        assert!(cache.get(&[1u8; 32]).is_none());
        assert_eq!(
            cache.get(&[2u8; 32]).map(|l| l.entry_point),
            Some("b".to_owned())
        );
        assert_eq!(
            cache.get(&[3u8; 32]).map(|l| l.entry_point),
            Some("c".to_owned())
        );
    }
}
